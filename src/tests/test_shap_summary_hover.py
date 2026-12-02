# -*- coding: utf-8 -*-
"""Tests for interpretability plot hover tooltips (summary + other plots)."""
from __future__ import annotations

import os
import sys
import unittest

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


class _FakeCanvas:
    def __init__(self, figure):
        self.figure = figure
        self._cid = 0

    def mpl_connect(self, _event, _handler):
        self._cid += 1
        return self._cid

    def mpl_disconnect(self, _cid):
        return None

    def draw_idle(self):
        return None


class TestInterpretabilityPlotHover(unittest.TestCase):
    def test_collect_hover_points_from_beeswarm_collections(self):
        from shared.interpretability.interpretability_plot_style import collect_shap_summary_hover_points

        fig, ax = plt.subplots()
        try:
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['Forearm', 'Wrist'])
            ax.scatter(
                np.array([-1.0, 2.0]),
                np.array([0.0, 0.0]),
                c=np.array([10.5, 28.4]),
            )
            ax.scatter(
                np.array([0.5]),
                np.array([1.0]),
                c=np.array([3.2]),
            )
            points = collect_shap_summary_hover_points(ax)
            self.assertGreaterEqual(len(points), 3)
            forearm_vals = {
                p['feature_value'] for p in points if p['feature'] == 'Forearm'
            }
            self.assertIn(10.5, forearm_vals)
            self.assertIn(28.4, forearm_vals)
            wrist = [p for p in points if p['feature'] == 'Wrist']
            self.assertEqual(len(wrist), 1)
            self.assertAlmostEqual(wrist[0]['shap'], 0.5)
            self.assertAlmostEqual(wrist[0]['feature_value'], 3.2)
        finally:
            plt.close(fig)

    def test_attach_hover_for_summary_and_reject_unsupported(self):
        from shared.interpretability.interpretability_plot_style import attach_interpretability_plot_hover

        fig, ax = plt.subplots()
        try:
            ax.set_yticks([0])
            ax.set_yticklabels(['Forearm'])
            ax.scatter([1.0], [0.0], c=[12.0])
            canvas = _FakeCanvas(fig)
            self.assertTrue(attach_interpretability_plot_hover(canvas, plot_id='shap_summary'))
            self.assertTrue(getattr(fig, '_shap_summary_hover_enabled', False))
            self.assertFalse(attach_interpretability_plot_hover(canvas, plot_id='shap_waterfall'))
        finally:
            plt.close(fig)

    def test_attach_hover_for_bar_plot(self):
        from shared.interpretability.interpretability_plot_style import (
            attach_interpretability_plot_hover,
            collect_bar_hover_points,
        )

        fig, ax = plt.subplots()
        try:
            ax.barh([0, 1], [0.4, 0.8])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['Forearm', 'Wrist'])
            points = collect_bar_hover_points(ax)
            self.assertEqual(len(points), 2)
            canvas = _FakeCanvas(fig)
            self.assertTrue(attach_interpretability_plot_hover(canvas, plot_id='shap_bar'))
            self.assertTrue(getattr(fig, '_interpret_plot_hover_enabled', False))
        finally:
            plt.close(fig)

    def test_attach_hover_for_line_pdp(self):
        from shared.interpretability.interpretability_plot_style import (
            attach_interpretability_plot_hover,
            collect_line_hover_points,
        )

        fig, ax = plt.subplots()
        try:
            ax.plot([1, 2, 3, 4], [0.1, 0.2, 0.15, 0.3])
            ax.set_xlabel('Forearm')
            ax.set_ylabel('Predicted value')
            points = collect_line_hover_points(ax)
            self.assertGreaterEqual(len(points), 4)
            canvas = _FakeCanvas(fig)
            self.assertTrue(attach_interpretability_plot_hover(canvas, plot_id='pdp_single'))
        finally:
            plt.close(fig)

    def test_resolve_sample_id_for_beeswarm_point(self):
        from shared.interpretability.interpretability_plot_style import resolve_sample_id_for_beeswarm_point

        point = {
            'feature': 'Forearm',
            'feature_value': 28.4,
            'shap': 2.0,
        }
        sample_ids = ['case_a', 'case_b', 'case_c']
        feature_matrix = np.array([
            [10.5, 1.0],
            [28.4, 2.0],
            [3.2, 3.0],
        ])
        shap_matrix = np.array([
            [-1.0, 0.1],
            [2.0, 0.2],
            [0.5, 0.3],
        ])
        sid = resolve_sample_id_for_beeswarm_point(
            point,
            sample_ids=sample_ids,
            feature_matrix=feature_matrix,
            shap_matrix=shap_matrix,
            feature_names=['Forearm', 'Wrist'],
        )
        self.assertEqual(sid, 'case_b')

    def test_resolve_sample_id_uses_collection_index(self):
        from shared.interpretability.interpretability_plot_style import resolve_sample_id_for_beeswarm_point

        # SHAP beeswarm keeps original row order within each feature collection.
        sid = resolve_sample_id_for_beeswarm_point(
            {
                'feature': 'Forearm',
                'feature_value': 999.0,  # deliberately wrong; index should win
                'shap': -999.0,
                'index': 1,
                'collection_size': 3,
            },
            sample_ids=['case_a', 'case_b', 'case_c'],
            feature_matrix=np.array([[1.0], [2.0], [3.0]]),
            shap_matrix=np.array([[0.1], [0.2], [0.3]]),
            feature_names=['Forearm'],
        )
        self.assertEqual(sid, 'case_b')

    def test_enrich_beeswarm_points_adds_sample_id(self):
        from shared.interpretability.interpretability_plot_style import enrich_hover_points_with_sample_ids

        points = [{
            'feature': 'Forearm',
            'feature_value': 10.5,
            'shap': -1.0,
            'x': -1.0,
            'y': 0.0,
            'index': 0,
            'collection_size': 2,
        }]
        enriched = enrich_hover_points_with_sample_ids(
            points,
            sample_ids=['s1', 's2'],
            feature_matrix=np.array([[10.5], [28.4]]),
            shap_matrix=np.array([[-1.0], [2.0]]),
            feature_names=['Forearm'],
            mode='beeswarm',
        )
        self.assertEqual(enriched[0]['sample_id'], 's1')

    def test_fixed_sample_id_for_local_lime_bars(self):
        from shared.interpretability.interpretability_plot_style import (
            attach_interpretability_plot_hover,
            collect_bar_hover_points,
            enrich_hover_points_with_sample_ids,
        )

        fig, ax = plt.subplots()
        try:
            ax.barh([0, 1], [0.4, 0.8])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['Forearm', 'Wrist'])
            points = collect_bar_hover_points(ax)
            points = enrich_hover_points_with_sample_ids(
                points, fixed_sample_id='patient_42', mode='beeswarm',
            )
            self.assertEqual(points[0]['sample_id'], 'patient_42')
            canvas = _FakeCanvas(fig)
            self.assertTrue(
                attach_interpretability_plot_hover(
                    canvas,
                    plot_id='lime_local',
                    hover_context={'fixed_sample_id': 'patient_42'},
                ),
            )
        finally:
            plt.close(fig)



if __name__ == '__main__':
    unittest.main()
