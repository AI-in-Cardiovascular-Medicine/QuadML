# -*- coding: utf-8 -*-
"""SHAP dependence contribution helper: φ vs feature value, not model PDP."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


class TestShapDependenceHelpers(unittest.TestCase):
    def test_shap_values_as_2d_array_from_numpy(self):
        from shared.interpretability.interpretability_session import shap_values_as_2d_array

        mat = np.arange(12, dtype=float).reshape(4, 3)
        out = shap_values_as_2d_array(mat)
        np.testing.assert_array_equal(out, mat)

    def test_shap_values_as_2d_array_squeezes_class_axis(self):
        from shared.interpretability.interpretability_session import shap_values_as_2d_array

        values = np.zeros((5, 3, 2))
        values[:, 1, 1] = 7.0
        out = shap_values_as_2d_array(values, class_index=1)
        self.assertEqual(out.shape, (5, 3))
        np.testing.assert_array_equal(out[:, 1], np.full(5, 7.0))

    def test_resolve_feature_case_insensitive(self):
        from shared.interpretability.interpretability_session import resolve_shap_dependence_feature

        X = pd.DataFrame({'Age': [1, 2], 'BMI': [3, 4]})
        self.assertEqual(resolve_shap_dependence_feature(X, 'age'), 'Age')
        self.assertEqual(resolve_shap_dependence_feature(X, 1), 'BMI')

    def test_resolve_interaction_index_auto_none_and_feature(self):
        from shared.interpretability.interpretability_session import (
            SHAP_DEPENDENCE_COLOR_AUTO_LABEL,
            SHAP_DEPENDENCE_COLOR_NONE_LABEL,
            resolve_shap_dependence_interaction_index,
            shap_dependence_color_context_value,
        )

        X = pd.DataFrame({'Age': [1, 2], 'BMI': [3, 4]})
        self.assertEqual(resolve_shap_dependence_interaction_index(X, 'auto'), 'auto')
        self.assertEqual(
            resolve_shap_dependence_interaction_index(X, SHAP_DEPENDENCE_COLOR_AUTO_LABEL),
            'auto',
        )
        self.assertIsNone(resolve_shap_dependence_interaction_index(X, None))
        self.assertIsNone(
            resolve_shap_dependence_interaction_index(X, SHAP_DEPENDENCE_COLOR_NONE_LABEL),
        )
        self.assertEqual(resolve_shap_dependence_interaction_index(X, 'bmi'), 'BMI')
        self.assertEqual(shap_dependence_color_context_value(SHAP_DEPENDENCE_COLOR_NONE_LABEL), 'none')
        self.assertEqual(shap_dependence_color_context_value('Auto'), 'auto')
        self.assertEqual(shap_dependence_color_context_value('BMI'), 'BMI')

    def test_draw_calls_dependence_plot_with_shap_matrix_not_predict(self):
        from shared.interpretability.interpretability_session import draw_shap_dependence_contribution

        X = pd.DataFrame({'a': [0.0, 1.0, 2.0], 'b': [3.0, 4.0, 5.0]})
        shap_mat = np.array([[0.1, -0.2], [0.3, 0.0], [-0.1, 0.4]])
        captured = {}

        def fake_dependence_plot(ind, shap_values, features, **kwargs):
            captured['ind'] = ind
            captured['shap_values'] = shap_values
            captured['features'] = features
            captured['kwargs'] = kwargs

        with patch('shap.dependence_plot', side_effect=fake_dependence_plot):
            name = draw_shap_dependence_contribution(
                shap_mat, X, 'A', interaction_index='auto', show=False,
            )

        self.assertEqual(name, 'a')
        self.assertEqual(captured['ind'], 'a')
        np.testing.assert_array_equal(captured['shap_values'], shap_mat)
        pd.testing.assert_frame_equal(captured['features'], X)
        self.assertTrue(callable(getattr(captured['shap_values'], '__array__', None)))
        self.assertFalse(callable(captured['shap_values']))
        self.assertEqual(captured['kwargs']['interaction_index'], 'auto')

    def test_draw_passes_none_interaction_index_when_colour_off(self):
        from shared.interpretability.interpretability_session import draw_shap_dependence_contribution

        X = pd.DataFrame({'a': [0.0, 1.0], 'b': [3.0, 4.0]})
        shap_mat = np.array([[0.1, -0.2], [0.3, 0.0]])
        captured = {}

        def fake_dependence_plot(ind, shap_values, features, **kwargs):
            captured['kwargs'] = kwargs

        with patch('shap.dependence_plot', side_effect=fake_dependence_plot):
            draw_shap_dependence_contribution(
                shap_mat, X, 'a', interaction_index='None (no colour)', show=False,
            )

        self.assertIsNone(captured['kwargs']['interaction_index'])

    def test_draw_passes_chosen_colour_feature(self):
        from shared.interpretability.interpretability_session import draw_shap_dependence_contribution

        X = pd.DataFrame({'a': [0.0, 1.0], 'b': [3.0, 4.0]})
        shap_mat = np.array([[0.1, -0.2], [0.3, 0.0]])
        captured = {}

        def fake_dependence_plot(ind, shap_values, features, **kwargs):
            captured['kwargs'] = kwargs

        with patch('shap.dependence_plot', side_effect=fake_dependence_plot):
            draw_shap_dependence_contribution(
                shap_mat, X, 'a', interaction_index='B', show=False,
            )

        self.assertEqual(captured['kwargs']['interaction_index'], 'b')

    def test_draw_forwards_plot_color_and_cmap(self):
        from shared.interpretability.interpretability_session import draw_shap_dependence_contribution

        X = pd.DataFrame({'a': [0.0, 1.0], 'b': [3.0, 4.0]})
        shap_mat = np.array([[0.1, -0.2], [0.3, 0.0]])
        captured = {}

        def fake_dependence_plot(ind, shap_values, features, **kwargs):
            captured['kwargs'] = kwargs

        with patch('shap.dependence_plot', side_effect=fake_dependence_plot):
            draw_shap_dependence_contribution(
                shap_mat, X, 'a', color='#FF6F61', cmap='custom_cmap', show=False,
            )

        self.assertEqual(captured['kwargs']['color'], '#FF6F61')
        self.assertEqual(captured['kwargs']['cmap'], 'custom_cmap')

    def test_style_shap_figure_recolors_dependence_colormap_not_solid_dots(self):
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgb
        from shared.interpretability.interpretability_plot_style import (
            interpret_bar_colors_from_preset,
            shap_beeswarm_colormap,
            style_shap_figure,
        )

        class _Interpret:
            max_features = 5
            gui_mode = 'classification'

        fig, ax = plt.subplots()
        values = np.linspace(0.0, 1.0, 12)
        mapped = ax.scatter(values, values, c=values, cmap='viridis')
        solid = ax.scatter(values, values + 0.2, color='#1E88E5')
        grey = ax.scatter(values, values + 0.4, color='#777777')
        try:
            style_shap_figure(
                fig, _Interpret(), plot_kind='dependence',
                bar_color_preset='Coral / Steel',
            )
            positive, negative = interpret_bar_colors_from_preset('Coral / Steel')
            expected = shap_beeswarm_colormap(negative, positive)
            high = np.array(mapped.get_cmap()(1.0)[:3])
            self.assertTrue(np.allclose(high, np.array(expected(1.0)[:3]), atol=0.12))
            solid_rgb = np.array(solid.get_facecolors()[0, :3])
            self.assertTrue(np.allclose(solid_rgb, to_rgb('#1E88E5'), atol=0.08))
            grey_rgb = np.array(grey.get_facecolors()[0, :3])
            self.assertTrue(np.allclose(grey_rgb, to_rgb('#777777'), atol=0.08))
        finally:
            plt.close(fig)

    def test_style_shap_figure_classification_uses_dark_axes_in_dark_mode(self):
        import matplotlib.pyplot as plt
        from shared.gui.gui_theme import is_dark_mode, matplotlib_theme_tokens
        from shared.interpretability.interpretability_plot_style import style_shap_figure

        if not is_dark_mode():
            self.skipTest('Dark-mode-only styling check')

        class _Interpret:
            max_features = 5
            gui_mode = 'classification'

        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        try:
            style_shap_figure(fig, _Interpret(), plot_kind='dependence')
            expected = matplotlib_theme_tokens(True)['axes']
            self.assertEqual(ax.get_facecolor(), expected)
        finally:
            plt.close(fig)

    def test_style_shap_figure_recolors_violin_fill_patches(self):
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgb
        from shap.plots.colors import red_blue_no_bounds
        from shared.interpretability.interpretability_plot_style import (
            interpret_bar_colors_from_preset,
            shap_beeswarm_colormap,
            style_shap_figure,
        )

        class _Interpret:
            max_features = 5
            gui_mode = 'classification'

        fig, ax = plt.subplots()
        x = np.array([0.0, 1.0])
        ax.fill_between(x, 0.0, 1.0, color=red_blue_no_bounds(0.0))
        ax.fill_between(x, 1.0, 2.0, color=red_blue_no_bounds(1.0))
        try:
            style_shap_figure(
                fig, _Interpret(), plot_kind='violin',
                bar_color_preset='Coral / Steel',
            )
            positive, negative = interpret_bar_colors_from_preset('Coral / Steel')
            cmap = shap_beeswarm_colormap(negative, positive)
            fills = list(ax.collections)
            self.assertGreaterEqual(len(fills), 2)
            low = np.array(fills[0].get_facecolors()[0, :3])
            high = np.array(fills[1].get_facecolors()[0, :3])
            self.assertTrue(np.allclose(low, np.array(cmap(0.0)[:3]), atol=0.12))
            self.assertTrue(np.allclose(high, np.array(cmap(1.0)[:3]), atol=0.12))
            self.assertFalse(np.allclose(low, to_rgb('#1e88e5'), atol=0.05))
        finally:
            plt.close(fig)

    def test_decision_plot_figsize_uses_wider_layout_for_long_names(self):
        from shared.interpretability.interpretability_plot_style import (
            _decision_plot_figsize,
            _subplot_margins_for_feature_names,
            interpretability_display_figsize,
        )

        names = ['mean concave points', 'worst concave points', 'concave points error']
        width, height = _decision_plot_figsize(names, max_features=len(names))
        self.assertGreaterEqual(width, 11.5)
        self.assertLessEqual(width, 20.0)
        self.assertGreaterEqual(height, 7.5)

        w, h = interpretability_display_figsize(
            'shap_decision', feature_names=names, max_features=len(names),
        )
        self.assertAlmostEqual(w, width)
        self.assertAlmostEqual(h, height)

        left, right, top, _bottom = _subplot_margins_for_feature_names(names, 'summary')
        self.assertLess(left, 0.78)
        self.assertGreater(right, 0.75)
        self.assertGreaterEqual(top, 0.90)

    def test_waterfall_plot_figsize_uses_centered_layout(self):
        from shared.interpretability.interpretability_plot_style import (
            _waterfall_plot_figsize,
            interpretability_display_figsize,
        )

        tick_labels = ['0.525 = plas', '1.6 = preg', '0.096 = mass', '0.375 = age', '0.085 = pedi']
        width, height = _waterfall_plot_figsize(
            tick_labels, max_features=len(tick_labels), tick_labels=tick_labels,
        )
        self.assertGreaterEqual(width, 10.5)
        self.assertLessEqual(width, 18.0)
        self.assertGreaterEqual(height, 7.5)

        w, h = interpretability_display_figsize(
            'shap_waterfall', feature_names=tick_labels, max_features=len(tick_labels),
        )
        self.assertAlmostEqual(w, width)
        self.assertAlmostEqual(h, height)


class TestShapDependencePlotConfigs(unittest.TestCase):
    def test_kernel_shap_includes_dependence_contribution(self):
        from shared.app.survival_loader import (
            get_interpretability_plot_groups,
            get_plot_configs,
            interpretability_plot_label,
        )

        configs = get_plot_configs('Kernel SHAP', 'classification')
        config_ids = {entry[3] for entry in configs}
        self.assertIn('kernel_shap_pdp', config_ids)
        self.assertEqual(
            interpretability_plot_label('Kernel SHAP', 'kernel_shap_pdp', 'classification'),
            'Dependence Scatter Plot',
        )
        grouped_ids = {
            pid
            for _title, ids in get_interpretability_plot_groups('Kernel SHAP', 'classification')
            for pid in ids
        }
        self.assertEqual(config_ids, grouped_ids)


if __name__ == '__main__':
    unittest.main()
