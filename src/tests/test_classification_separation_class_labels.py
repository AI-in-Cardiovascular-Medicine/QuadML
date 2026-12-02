# -*- coding: utf-8 -*-
"""Class Probability Distribution: OvR positives follow the training code even when
a class is absent from the split; legends/titles use class names."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.classification_visualization import separation_payload_for_class  # noqa: E402
from classification.classification_plots import ClassificationPlots  # noqa: E402


def _external_without_class_0():
    y_true = np.array([1.0, 2.0, 1.0, 2.0, 2.0])
    y_proba = np.array([
        [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7], [0.0, 0.1, 0.9],
    ])
    return {'y_true': y_true, 'y_proba_ovr': y_proba, 'class_names': ['A', 'B', 'C']}


def test_positives_follow_training_code_when_class_absent():
    payload = separation_payload_for_class(_external_without_class_0(), 2)  # class C
    np.testing.assert_array_equal(payload['y_true'], [0, 1, 0, 1, 1])
    assert payload['class_label'] == 'C'
    absent = separation_payload_for_class(_external_without_class_0(), 0)  # class A: no rows
    assert absent['y_true'].sum() == 0


def _render(payload):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ClassificationPlots()._render_separation_axes(ax, payload, subset='External')
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    title = ax.get_title()
    plt.close(fig)
    return labels, title


def test_ovr_legend_and_title_name_the_class():
    labels, title = _render(separation_payload_for_class(_external_without_class_0(), 2))
    assert labels == ['Rest', 'C']
    assert 'C vs Rest' in title


def test_binary_legend_uses_display_names():
    payload = {
        'y_true': np.array([0.0, 1.0, 0.0, 1.0]),
        'y_scores': np.array([0.2, 0.8, 0.3, 0.7]),
        'class_display': ('healthy', 'disease'),
    }
    labels, title = _render(payload)
    assert labels == ['healthy', 'disease']
    assert 'vs Rest' not in title


def test_binary_without_names_keeps_codes():
    payload = {'y_true': np.array([0.0, 1.0, 0.0, 1.0]), 'y_scores': np.array([0.2, 0.8, 0.3, 0.7])}
    assert _render(payload)[0] == ['Class 0', 'Class 1']
