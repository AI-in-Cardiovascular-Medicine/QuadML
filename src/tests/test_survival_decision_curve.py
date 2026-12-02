# -*- coding: utf-8 -*-
"""Survival stdca (Vickers) decision-curve math, cache, and viz wiring."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
_SURVIVAL_DIR = _CODE_DIR / 'survival_analysis'
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _uncensored_probe():
    """10 events at t=100, 10 censored at t=400; horizon 200 days."""
    duration = np.array([100.0] * 10 + [400.0] * 10)
    event = np.array([1] * 10 + [0] * 10)
    return duration, event


class TestSurvivalStdcaMath(unittest.TestCase):
    def test_thresholds_exclude_one(self):
        from survival_metrics import decision_curve_thresholds

        t = decision_curve_thresholds(0.01)
        self.assertAlmostEqual(float(t[0]), 0.0, places=10)
        self.assertLess(float(t[-1]), 1.0)
        self.assertEqual(t.size, 100)

    def test_treat_none_is_always_zero(self):
        from survival_metrics import stdca_at_horizon

        duration, event = _uncensored_probe()
        risk = np.linspace(0.1, 0.9, duration.size)
        payload = stdca_at_horizon(
            duration, event, risk, 200.0, thresholds=np.array([0.0, 0.2, 0.5]),
        )
        self.assertIsNotNone(payload)
        self.assertTrue(all(abs(v) < 1e-12 for v in payload['nb_none']))

    def test_pt_zero_matches_treat_all(self):
        from survival_metrics import stdca_at_horizon

        duration, event = _uncensored_probe()
        risk = np.linspace(0.05, 0.95, duration.size)
        payload = stdca_at_horizon(
            duration, event, risk, 200.0, thresholds=np.array([0.0]),
        )
        self.assertIsNotNone(payload)
        self.assertAlmostEqual(payload['nb_model'][0], payload['nb_all'][0], places=8)
        self.assertGreater(payload['prevalence'], 0.0)
        self.assertLessEqual(payload['prevalence'], 1.0)

    def test_empty_treat_group_is_zero(self):
        from survival_metrics import stdca_at_horizon

        duration, event = _uncensored_probe()
        risk = np.full(duration.shape, 0.1)
        payload = stdca_at_horizon(
            duration, event, risk, 200.0, thresholds=np.array([0.9]),
        )
        self.assertIsNotNone(payload)
        self.assertAlmostEqual(payload['nb_model'][0], 0.0, places=12)

    def test_perfect_ranking_beats_treat_all_at_mid_threshold(self):
        from survival_metrics import stdca_at_horizon

        duration, event = _uncensored_probe()
        risk = np.array([0.9] * 10 + [0.1] * 10)
        payload = stdca_at_horizon(
            duration, event, risk, 200.0, thresholds=np.array([0.0, 0.5]),
        )
        self.assertIsNotNone(payload)
        self.assertAlmostEqual(payload['nb_model'][0], payload['nb_all'][0], places=8)
        self.assertGreater(payload['nb_model'][1], payload['nb_all'][1])

    def test_none_when_survival_probs_missing(self):
        from survival_metrics import decision_curve_for_eval_times

        duration, event = _uncensored_probe()
        self.assertIsNone(
            decision_curve_for_eval_times(duration, event, None, [200.0]),
        )

    def test_stacked_slice_nearest_horizon(self):
        from survival_metrics import (
            decision_curve_for_eval_times,
            slice_decision_curve_at_horizon,
        )

        duration, event = _uncensored_probe()
        times = np.array([100.0, 200.0, 365.0])
        # High S(t) for last 10 (low risk), low S(t) for first 10 (high risk)
        surv = np.vstack([
            np.tile(np.array([0.1, 0.1, 0.1]), (10, 1)),
            np.tile(np.array([0.9, 0.9, 0.9]), (10, 1)),
        ])
        stacked = decision_curve_for_eval_times(duration, event, surv, times)
        self.assertIsNotNone(stacked)
        self.assertEqual(stacked['nb_model'].shape, (3, 100))
        sliced = slice_decision_curve_at_horizon(stacked, 210.0)
        self.assertIsNotNone(sliced)
        self.assertAlmostEqual(sliced['horizon'], 200.0, places=6)
        self.assertEqual(sliced['nb_model'].size, stacked['threshold'].size)


class TestSurvivalDecisionCurveCache(unittest.TestCase):
    def test_persist_and_load_roundtrip(self):
        from survival_metrics import decision_curve_for_eval_times
        from survival_plots import SurvivalPlots

        duration, event = _uncensored_probe()
        times = np.array([200.0, 365.0])
        surv = np.vstack([
            np.tile(np.array([0.2, 0.15]), (10, 1)),
            np.tile(np.array([0.8, 0.75]), (10, 1)),
        ])
        payload = decision_curve_for_eval_times(duration, event, surv, times)
        self.assertIsNotNone(payload)
        with tempfile.TemporaryDirectory() as tmp:
            path = SurvivalPlots.persist_decision_curve_cache(
                tmp, 'pipe_abc', payload, subset='test',
            )
            self.assertTrue(path and os.path.isfile(path))
            loaded = SurvivalPlots.load_decision_curve_cache(
                tmp, 'pipe_abc', subset='test',
            )
            self.assertIsNotNone(loaded)
            np.testing.assert_allclose(loaded['eval_times'], payload['eval_times'])
            np.testing.assert_allclose(loaded['nb_model'], payload['nb_model'], equal_nan=True)


class TestSurvivalDecisionCurveVizWiring(unittest.TestCase):
    def test_button_hidden_for_ssvm(self):
        from survival_visualization import plot_button_specs_for_model

        labels = [s[1] for s in plot_button_specs_for_model(
            'Survival Support Vector Machine (SSVM)',
        )]
        self.assertNotIn('decision_curve', labels)
        cox = [s[1] for s in plot_button_specs_for_model('Cox Proportional Hazards')]
        self.assertIn('decision_curve', cox)

    def test_compare_category_includes_decision_curve(self):
        from survival_visualization import (
            _SIDE_BY_SIDE_COMPARE_CATEGORIES,
            compare_plot_button_specs_for_models,
        )

        self.assertIn('decision_curve', _SIDE_BY_SIDE_COMPARE_CATEGORIES)
        cats = [s[4] for s in compare_plot_button_specs_for_models(
            ['Cox Proportional Hazards', 'Random Survival Forest (RSF)'],
        )]
        self.assertIn('decision_curve', cats)

    def test_color_toolbar_includes_external_when_results_include_external(self):
        import inspect
        from shared.gui.visualization_gui import VisualizationGUI

        self.assertTrue(VisualizationGUI._survival_chart_supports_color_toolbar(
            'decision_curve', live_curve=True,
        ))
        for key in ('external', 'test_external', 'train_test_external'):
            self.assertTrue(
                VisualizationGUI._viz_chart_includes_external(
                    VisualizationGUI._viz_split_to_chart_data_type(key),
                ),
                msg=key,
            )
        text = inspect.getsource(VisualizationGUI._show_survival_model_plot)
        assign = text.split('toolbar_data_type = survival_split_type', 1)[0]
        self.assertIn("'decision_curve'", assign.split('if category in (')[-1])

    def test_performance_charts_wire_pale_other_curves(self):
        from shared.gui.visualization_gui import VisualizationGUI

        self.assertIn('decision_curve', VisualizationGUI._PALE_OTHER_OVERLAY_CHART_TYPES)
        self.assertIn('td_auc_horizon', VisualizationGUI._PALE_OTHER_OVERLAY_CHART_TYPES)
        self.assertIn('calibration', VisualizationGUI._PALE_OTHER_OVERLAY_CHART_TYPES)
        self.assertIn('calibration_horizon', VisualizationGUI._PALE_OTHER_OVERLAY_CHART_TYPES)
        path = _CODE_DIR / 'shared' / 'gui' / 'visualization_gui.py'
        text = path.read_text(encoding='utf-8')
        self.assertIn("QCheckBox('Pale other curves')", text)
        toolbar = text.split('def _append_chart_text_style_toolbar')[1].split(
            'def _populate_viz_split_combo',
        )[0]
        self.assertIn('_append_pipeline_curve_color_row', toolbar)

    def test_live_redraw_false_without_cache(self):
        from survival_visualization import live_redraw_available

        row = {
            'type': 'csv',
            'data': {
                'Survival Model': 'Cox Proportional Hazards',
                'Feature Selection': 'None',
                'Scaling Method': 'None',
                'Imputation Algorithm': 'None',
            },
        }
        self.assertFalse(
            live_redraw_available([row], tempfile.gettempdir(), 'decision_curve'),
        )


if __name__ == '__main__':
    unittest.main()


def test_horizon_beyond_followup_left_empty(capsys):
    """No net benefit where nobody is followed up to the horizon."""
    import numpy as np

    from survival_metrics import (
        decision_curve_for_eval_times,
        slice_decision_curve_at_horizon,
        stdca_at_horizon,
    )

    rng = np.random.RandomState(0)
    duration = rng.uniform(10, 100, 80)
    event = rng.binomial(1, 0.5, 80)
    times = [50.0, 150.0]  # 150 is beyond the cohort's maximum follow-up
    surv = np.column_stack([np.full(80, 0.7), np.full(80, 0.4)])
    surv[:, 0] -= rng.uniform(0, 0.3, 80)

    assert stdca_at_horizon(duration, event, 1 - surv[:, 1], 150.0) is None
    curve = decision_curve_for_eval_times(duration, event, surv, times)
    assert np.isfinite(curve['nb_model'][0]).any()
    assert np.isnan(curve['nb_model'][1]).all() and np.isnan(curve['km_incidence'][1])
    assert 'beyond' in capsys.readouterr().out
    assert slice_decision_curve_at_horizon(curve, 150.0) is None
    assert slice_decision_curve_at_horizon(curve, 50.0)['horizon'] == 50.0
